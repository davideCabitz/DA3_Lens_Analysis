# TODO

Legend: [x] done · [~] in progress · [ ] open · [!] waiting for the user (Kaggle run)
Rules: all compute on Kaggle (docs/BASELINE_RUNBOOK.md); the user commits and pushes.
Strategy: **baseline = released DA3 weights**; enhancements are measured against them (docs/PLAN.md).

## Main track: reproduce the published results with the released weights
- [x] Paper read; official code / checkpoints / licenses / benchmark data located
- [x] Our implementation of the released architecture (`da3-*` presets) + key mapping
- [x] Parity DA3-SMALL / DA3-BASE vs official code (local CPU: depth ≤ 1.9e-5)
- [x] Benchmark adapter on the released harness; our metrics = official to round-off
- [!] Kaggle account (phone-verified), repo pushed, notebooks imported (runbook Step 0)
- [!] `00_setup`: Kaggle limits, unit tests (87 on 2026-11-22), GPU sanity checks
- [!] `01_parity` on GPU
- [!] `03_eval` timing run (HiRoom, 2 scenes)
- [!] `03_eval` main run: HiRoom, 7Scenes, DTU-64 (all scenes), DA3-SMALL + DA3-BASE
- [ ] `03_eval` DTU, ScanNet++, ETH3D (one per session, disk permitting)
- [ ] reports/baseline.md: our numbers vs paper Tab. 2 / Tab. 3, discussion of gaps
- [ ] optional: DA3-LARGE-1.1 (parity first; CC BY-NC; not the paper's checkpoint)

## Next: enhancements (against the released weights, one change at a time)
Top 3 from the multi-agent study (docs/da3_enhancement_report.md §4–5). Run the gates before writing method code.
- [ ] Gates (step 1, ~4–6 GPU-h): dump DA3 outputs (with the baseline run), E_c noise probe (read D_C / ray outputs,
      not the returned input poses), uniform-resolution curve, region-zoom oracle on ETH3D, KITTI unposed-vs-posed check
- [x] Comparison layer: standard result records (`src/da3/compare/`, `experiments/results/`), notebook `09_compare_all`,
      `scripts/compare_results.py`; `eval_bench.py` writes a record for every run (docs/ENHANCEMENTS_RUNBOOK.md)
- [~] #1 DA3 Self-Audit (training-free): implemented (`src/da3/enhancements/self_audit/`, `scripts/self_audit_eval.py`,
      notebook `05_self_audit`, tests `tests/test_self_audit.py` + `tests/test_compare.py`): failure detector, per-view
      head/ray pose choice + fusion, triple-collocation σ, E_c residual; the gate dump is part of this run
  - [!] `00_setup` on Kaggle: the new unit tests must pass (pytest runs all tests)
  - [x] `05_self_audit` quick check (`MAX_SCENES = 2`, DA3-Small, 2026-11-25): end to end incl. F1; records in
        `experiments/results/`, summary in reports §4.0 (smoke test, no gate decisions). Finding: our DLT ray
        solver is far worse than the official RANSAC one (DTU-64 AUC@3 1.9 vs 33.2)
  - [x] `05_self_audit` full run, DA3-Small (2026-11-26, commit `7779f8a`, all scenes): gates G1 n.a., G2 PASS,
        G3 FAIL, G4 FAIL -> not adopted; measured findings kept (fusion +1.2 AUC@3 on HiRoom, oracle headroom
        ~2 AUC@3, head-vs-ray quality dataset-dependent); DA3-Base not run (gates failed, project moved to #4)
  - [x] records copied into `experiments/results/{baseline,self_audit}/`, figures + post-hoc statistics in
        `reports/figures/self_audit/full_da3-small/` (`scripts/self_audit_posthoc_stats.py`); report filled
  - [ ] user: commit the new records, figures, script and report
- [~] #2 Foveated DA3 (training-free): implemented (`src/da3/enhancements/foveated/`, `scripts/foveated_eval.py`,
      `eval_bench.py --foveated / --process-res / --meter`, notebook `06_foveated`, tests `tests/test_foveated.py`):
      mixed-resolution routing (bit-identical at equal resolution), attention-mass balancing, probe (gates 1 + 3),
      large-view protocol, Sec. 6 runs with per-view analysis, region zoom on ETH3D (gate 2); pre-registered
      statistics (docs/FOVEATED_ANALYSIS_PLAN.md: scene-bootstrap CIs, three-way gates, A/A noise floor)
  - [!] `06_foveated` quick check (`MAX_SCENES = 2`, pose only), then session 1 (view level) and session 2 (zoom);
        share `summary.md` + `gates.json`
  - [ ] copy `foveated/results/*` into `experiments/results/` and commit; fill reports/enhancement_2_foveated.md
- [ ] #3 Pose-conditioned self-distillation (LoRA, 1-2 sessions): needs a few KITTI raw drives (user download);
      controls: pose-only LoRA, own-output LoRA, Free Geometry
- [~] enhancement: motion-robust DA3 (docs/DYNAMIC_SCENES.md §4): C2 masked ray-map poses, C3 key-masking study,
      stretch C4 motion-aware LoRA. C1 (pose-conditioned 2nd pass) is now only a cited component: the mechanism is
      published (ScaRF-SLAM, DAVIO, VIDAR). Prior-work check 2026-11-19 (Dyna3 already does masks + 4D on DA3)
- [~] #3 LoRA (E3), plan v2 (4-day scope, logged in docs/LORA_ANALYSIS_PLAN.md before any result):
      `src/da3/lora.py`, `lora_train.py`, `lora_stats.py`, `data/kitti.py`; scripts `prepare_kitti.py`,
      `lora_check.py`, `kitti_eval.py`, `train_lora.py`, `lora_analysis.py`, `compare_reconstructions.py`;
      `--adapter` in `eval_bench.py` / `infer.py`; notebooks `07_lora` + `07_lora_colab` (parts A-I); tests
  - [x] session 1 (Kaggle, 2026-11-25): A platform check passed (bit-identical, 0.57 s/step, 2 GB); B 25 drives
        downloaded from KITTI; C go/no-go = **NO-GO** (posed depth ratio 0.995; cameras ~2x better):
        reports/enhancement_3_lora.md §4.0-4.1
  - [!] session 2: training anyway as a logged deviation (IGNORE_GONOGO = True), exploratory; then F, I
  - [ ] session 3: part G (Sec. 6, split over Kaggle / Colab), then I again
  - [ ] copy `lora/results/*` into `experiments/results/`; fill reports/enhancement_3_lora.md §4.2-4.5; fountain / photo set
- [~] #4 lens-consistent DA3 (P1, chosen 2026-11-26 after #1-#3 failed their gates; docs/LENS.md): implemented
      (`src/da3/enhancements/lens/`, `scripts/lens_eval.py`, `scripts/lens_demo.py`, `scripts/colmap_reference.py`,
      `eval_bench.py --lens`, records with `protocol.input`, notebook `10_lens`, tests `tests/test_lens.py`,
      pre-registered plan `configs/lens_analysis.yaml`)
  - [x] `10_lens` full run, DA3-Small (2026-11-27): L0 PASS, L1 PASS (scale ratio 1.893), L2 FAIL (1.168),
        L3 PASS but negligible (+0.21 AUC@30), L4 FAIL (zoom error 0.47). P1 with the true zoom: +16.0 AUC@30 (padded +19.3).
        Reports filled: reports/enhancement_4_lens.md, LENS.md §12
  - [ ] novelty: read the body of arXiv 2611.17903 ("Zoom In, Scale Out", monocular zoom = moving closer) before the slides
  - [x] plan v2 pre-registered (`configs/lens_analysis_v2.yaml`): Part A padded P1 confirmation, Part B D1 nested detail
  - [x] D1 implemented: arm `nest_oracle` (`src/da3/enhancements/lens/detail.py`, adapter), detail metric, notebook 10 part 3b
  - [x] `10_lens` session 3, plan v2 (2026-11-27, commit 4277ecd, 48 min):
        - V1 PASS ×3 (+15 to +18 AUC@30); V2 INCONCLUSIVE ×3 (padded ≈ unpadded); V3 PASS / INCONCLUSIVE / FAIL;
        - D1 PASS at 2× (gradient error −52%, cameras identical); D1 decision n.a. (no eligible 3× scene).
        Reports: LENS.md §12 "Plan v2", reports/enhancement_4_lens.md §4.5
  - [ ] copy `lens/results/*` from the v2 `lens_results.zip` (it contains the v1 records too) into `experiments/results/`, commit
  - [x] D1 token-matched control implemented (2026-11-29): arm `nestlow_oracle`, plan `configs/lens_analysis_v3.yaml`
        (C1-C3), notebook 10 part 3c, tests
  - [x] `10_lens` session 4, plan v3 (2026-11-30, DA3-Small, HiRoom 2×): C1 INCONCLUSIVE (tight null), C2 / C3 PASS.
        D1's gain = tokens; extra pixels' share −0.4% [−1.4%, +0.4%]. LENS.md §12 "Plan v3"
  - [ ] copy `lens/results/lens/lens_da3-small_z2_f30__analysis_v3.json` (v3 `lens_results.zip`) into
        `experiments/results/lens/`, commit
  - [x] photo demo: arm `detail` (P1 + D1, `nest_into`) and `--plan-only` EXIF check in `lens_demo.py`; demo-only recipe
        in ENHANCEMENTS_RUNBOOK.md 3d
  - [x] photo demo run, fountain with zoom (2026-11-29, DA3-Base, 46 photos 0.5x / 1x / 2x, COLMAP 46/46): P1 AUC@30
        44.3 -> 55.3, camera error -37% (0.5x -64%, 1x -37%, 2x +25%); released not under-reading real 2x (first written ~1.74x, corrected ~2.4x);
        D1 neutral. LENS.md §12 "Photo demo", report §4.4
  - [x] `lens_up` + DA3-Small / Base / Large on the same photos (2026-11-29, conf 50): real 2x perceived as ~2.1x /
        2.4x / 2.5x after the COLMAP correction (synthetic: 1.08x); P1 helps Base, mixed for Large, hurts Small; `lens_up` dropped (fails U3 on
        its design set, Small collapses); D1 no gain; sky removed. LENS.md §12 "Photo demo, three models"
  - [-] fresh photo set for U1-U3: not needed (`lens_up` dropped)
  - [x] Blender (DA3-Large): released visually better than detail (ghosted statue top) -> cause: P1 head focal for
        0.5x / 2x (1.25 / 0.52). Post-hoc arms `lens_k` / `detail_k` (EXIF focal lengths, no extra pass), criteria
        K1-K3 fixed in LENS.md §10 before the run
  - [x] demo run with `lens_k` / `detail_k`, three models (2026-11-30): K1 PASS x3, K2 FAIL for Small and Large ->
        #4 closed on real photos (LENS.md §12 "EXIF focal lengths"); COLMAP 2x focal ~30% too long (checked by feature
        matching vs EXIF) -> 48 mm columns biased, "perceived 2x" corrected to ~2.1x / 2.4x / 2.5x
  - [x] Blender check (Base lens_k vs released): no better result, duplicated basin -> IMG_4871 misplaced in every P1
        arm of Base and silently skipped by the reprojection metric (Base K2 pass = artifact); demo now reports photos
        without overlap
  - [x] v3 benchmark control (D1 tokens vs pixels): run 2026-11-30, see session 4 above
  - [ ] final write-up / slides for #4 (benchmark fix + real-photo findings)
  - [ ] `--focal-source da3` on real photos (P1 without EXIF)
  - [ ] D1 variant: detail pass in DA3's pose-conditioned mode (paper Sec. 3.2)
  - [ ] D2: PnPf zoom estimate for unlabeled zoom (gate: L4 criterion)
  - [ ] photo demo: needs a *zoomed* set (same walk + 2-3x details + some 0.5x, JPG with EXIF); the no-zoom statue set is single-lens
  - [x] notebook 04: COLMAP cameras for your photos (`CAMERAS = "colmap"`, `infer.py --poses`), `--conf-percentile 60`,
        `--turntable-crop 1.0` (fix for the collapsed 360-degree statue walk)
  - [x] statue with COLMAP cameras: clean (34/34 registered, 262-degree arc). Blender 5.3 drew points.ply as streaks ->
        blender_import.py now reads the PLY itself; every reconstruction also writes a demo-style scene.glb
  - [x] the online demo runs DA3NESTED-GIANT-LARGE-1.1 (its own cameras match COLMAP within degrees): notebook 04
        `OFFICIAL_REFERENCE` reproduces it (reference only); comparisons stay same-model (small / base / large)
  - [ ] DA3-Base run (optional)
- [ ] #5 ZoomNest (training-free; docs/ZOOMNEST.md, plan drafted 2026-11-30 after v3: detail follows tokens)
  - [x] plan reviewed; `configs/zoomnest_analysis.yaml` frozen 2026-11-30 (SHA-256 e6506c9aacd6, ZOOMNEST.md §14)
  - [x] implemented 2026-11-30 (not run): `src/da3/enhancements/zoomnest/` (spec, geometry, roi, views, nest, fusion,
        protocol, adapter), `tests/test_zoomnest.py`, `eval_bench.py --zoomnest`, `zoomnest_eval.py` inspect / protocol /
        parity, notebook `11_zoomnest` parts 0-1
  - [x] `11_zoomnest` session 1 (2026-11-30): 98 tests pass, Z0 PASS (Small); inspect: ETH3D laser GT ~10% of a
        photo, DTU GT = STL + Plane (no per-image depth); HiRoom / DTU plans OK, ETH3D plan 12 / 44 zoomed photos
  - [x] fixes before any gate run (ZOOMNEST.md §14): level-2 margin applied twice; protocol v2 (ETH3D min_valid 0.2 +
        fallback source frames); DTU regions from visible STL points; `views` / `analyse`; notebook parts 2-5
  - [x] session 2, first attempt (2026-11-30): 103 tests, Z0 v2 PASS (Small + Base), v2 plans (ETH3D 43 / 44); stopped
        in `zoomnest_gtcam` on ETH3D (level-2 tile outside its photo -> empty render). Fixed (ZOOMNEST.md §14 fix 6) +
        regression test + smoke run (part 1b)
  - [x] session 2, second attempt (2026-11-30 / 12-01): cancelled by Kaggle at 12 h (no output). HiRoom smoke OK; DTU
        local CD took 4-7 h per scene (unbounded KD-tree search). Fixed (ZOOMNEST.md §14 fix 7); notebook: 11 h time
        budget, background scoring, runs by importance, timing.json
  - [x] session 2, third attempt (2026-12-01): stopped at the 11 h budget in the DTU smoke (region metric 1-3 h per
        scene; fix 8). Smoke: level-2 arms worse than released on HiRoom and DTU scan1 (also with GT cameras)
  - [x] session 2, fourth attempt (2026-12-01 / 02, resumed): Z1 HiRoom half done, ETH3D `released` scoring killed
        (out of RAM, exit -9; fix 9). Fifth attempt (partner, old notebook cells): killed again with 1 worker
        -> fix 10: ETH3D pose only (ZOOMNEST.md §14); `NB_VERSION` guard. HiRoom alone: `zoomnest_gtcam` / `released` 1.15 [1.07, 1.24], worse in 28 / 30 scenes;
        frames whose depth level 2 replaced: block +41%, per-view +20%. Post-hoc diagnostic added (ZOOMNEST.md §14)
  - [x] sixth attempt (2026-12-03, partner's account, 1.5 h): **Z1 FAIL** 1.181 [1.107, 1.272] (Small, n = 41) ->
        #5 CLOSED (pre-registered stop). Diagnostic: level 2 has no extra detail on its own pixels (1.005
        [0.958, 1.063]); the loss is the transfer (60% at the borders where level 2 meets level 1, 27% inside, 13%
        seams); DA3 reads the level-2 focal at 0.78x (HiRoom); exact cameras do not rescue it (ZOOMNEST.md §14).
        Records in `experiments/results/zoomnest/`, reports in `reports/figures/zoomnest/z1_da3-small/`
  - [-] not run (Z1 FAIL, pre-registered stop): Z2-Z4, Z5 (Base), ablations, `released_1x` vs Tab. 2 / 3,
        `scripts/zoomnest_demo.py` / Fountain_Zoom demo (R1-R4), DA3-Large
  - [ ] reports/enhancement_5_zoomnest.md (negative result + diagnostic, link to #4's D1 / v3); slides
- [ ] Zoom-detail demos 3a / 3b (docs/ZOOM_DETAIL.md; demos, not enhancements: is the zoom detail usable outside DA3?)
  - [x] implemented 2026-12-03 (not run): `src/da3/zoomdetail/` (photos, geom, da3pass, colmap_io, gs, imagemetrics,
        warp), `scripts/zoom_detail.py`, `tests/test_zoomdetail.py`, notebooks `12_zoom_gs` (3a: gsplat from DA3 with /
        without the 2x photos, vs COLMAP start) and `13_zoom_mvs` (3b: COLMAP MVS with / without the 2x photos vs DA3's
        cloud, GT-free warp test); decision rules stated before the runs (ZOOM_DETAIL.md §5)
  - [x] 12 run 2026-12-04 (3a): **no clear gain** (§5 rule, mixed signs). The DA3 start loses 2.45 dB to the COLMAP
        start (floaters): DA3-Large's cameras are ~1° / 12-18 px off, the training's pose refinement (lr 2e-5) barely
        moves them, and the 2x photos make them worse (median 0.64° -> 0.96°, max 2.5° -> 7.1°), which confounds the
        registered comparison. Records + panels in `reports/figures/zoom_detail/3a_gs/`; ZOOM_DETAIL.md §8.
        `gs-report` now prints the camera check itself.
  - [x] 13 first run 2026-12-04: MVS arms failed when writing `fused.ply` (pycolmap 4.2.1 `stereo_fusion` defaults
        to `output_type="bin"` = a model directory); fixed in `colmap_io.dense` (`output_type="ply"` + export
        fallback). DA3 arms ran: preliminary no gain (2 / 8 pairs), final with all 4 arms
  - [x] 13 rerun 2026-12-04 (commit fde5604): all 4 clouds (MVS 719k / 681k points), but the warp test is invalid:
        `warp.splat` draws MVS points as 1 px (footprint 1.7-1.9 px, radius `floor(0.5 * foot)` = 0) and DA3 points
        as 3 x 3, so the common 7 x 7 windows are 0-1917 px per pair (4 / 8 pairs empty); §5 rule not evaluable;
        DA3 vs DA3 no gain; MVS vs MVS not measured. Records `reports/figures/zoom_detail/3b_mvs/`, ZOOM_DETAIL.md §8
  - [x] warp-test fix implemented (after the second run, labelled so): `warp.splat` radius `ceil((foot - 1) / 2)`,
        splat size = median 4th-neighbour distance (`median_spacing(k=4)`), `warp.fill_ratio`; `mvs-eval` checks
        (fill >= 0.8 for every arm, pair measurable with >= 1000 common window pixels), per-pair table, §5 verdicts;
        7 new unit tests
  - [x] 13 third session 2026-12-04 (scoring only, commit 0cb3599): checks pass (fill 0.92-0.99, 8 / 8 pairs
        measurable); **MVS no gain** (2 / 8, clouds practically identical); **DA3's cloud "gain" by the §5 rule**
        (6 / 8 = threshold, −0.006 vs a 0.08 gap to MVS, mixed on IMG_4877; likely more depth maps / tokens, no
        virtual control in 3b). Records `reports/figures/zoom_detail/3b_mvs/` (second run in `run2_invalid/`);
        ZOOM_DETAIL.md §8. **3a / 3b done**
  - [x] exploratory 3a arms implemented (ZOOM_DETAIL.md §5b, rules stated before the run): `gs_colmap_nozoom`
        (own SfM `nozoom`), `gs_da3_po` / `gs_da3_nozoom_po` (one Adam per photo, camera lr 1e-3 -> 1e-5;
        `gs.train(pose_per_camera, pose_lr_final)`); `gs-report` computes the verdicts (E1-E3)
  - [x] exploratory 3a arms §5c implemented (no 0.5× photos; rules E4 / E5 stated before the run): `gs_colmap_1x`,
        `gs_colmap_1x2x`, `gs_colmap_1xv2x` (virtual 2× views rendered from the same-spot 0.5× originals,
        `photos.add_virtual_zooms`, `zoom_detail.py virtual`)
  - [x] photo check of Fountain_Zoom (ZOOM_DETAIL.md §2): no defective photo, none removed (all earlier results use
        the 46 photos)
  - [x] 12 second session 2026-12-04 (NB_VERSION 2026-12-04c, commit fde5604): E1 / E3 / E4 / E5 no clear gain,
        E2 COLMAP start better (`gs_da3_po` −2.94 dB); the virtual 2× matches the real 2× (+0.46 vs +0.41 dB over
        `1x`); fine detail missing in every arm (post-hoc band analysis), so the limit is the reconstruction, not
        the photos; 0.5× photos not destructive (±0.2 dB on the 2× views). Records + §8 updated. **3a closed on this
        photo set**
  - [ ] optional: a cleaner photo set (1× / 2× same-spot pairs, 10+, exposure lock, few people) for a test with
        statistics -> superseded by demo 3c below
  - [ ] figures (panels, fly-through) for the #5 report / slides
- [ ] Demo 3c: far photos + zoomed photos of details (docs/FAR_ZOOM.md; a demo, not an enhancement)
  - [x] plan, capture checklist, hold-out rule and decision rules G1-G4 / checks V1-V5 stated before the capture
        (2026-12-05)
  - [x] implemented 2026-12-05 (not run): far + zoom layout in `photos.py` (roles from folders checked against EXIF,
        hold-out rule, subsets, EXIF lens model / digital-crop check, virtual views `v` / `c`), reference stereo
        (`colmap_io.dense(only=, sources=)`), `refgeom.py` (regions, F-score vs the reference, region ICP, sign tests),
        `zoom_detail.py fz-report` / `geom-eval` / `mvs-eval --compare`, 6 tests, notebook `14_far_zoom`
  - [ ] capture (FAR_ZOOM.md §3), sort into far/ zoom/<detail>/ reference/<detail>/, Kaggle dataset; photo log
  - [ ] run 14 (both parts, or one part per account), analyse, FAR_ZOOM.md §12
- [ ] "enhancement experiment" template (config + eval command)
- [ ] VGGT / Pi3 / DA2 comparisons (not started)

## Optional: from-scratch reduced-scale training (`paper-*`, for architectural ablations)
- [x] `paper-*` presets (paper text + reference-view camera token), losses, data converters, train.py
      (fp16, exact resume, `--time-budget-h`), overfit sanity on CPU
- [ ] `02_train` on Kaggle: check the DASVO TartanAir layout, then training sessions

## Demo
- [x] infer.py (multi-view and `--per-image` depth + ray maps), exports, blender_import.py
- [x] headless Blender check (local CPU, ≤ 0.76 px)
- [ ] `04_demo_export` on Kaggle with your photos (docs/KAGGLE_EXAMPLES.md)
